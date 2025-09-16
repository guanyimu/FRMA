import numpy as np
import ray
import gym
import torch
import time
import builtins
import os
import sys
from contextlib import redirect_stdout
from algorithm.utils.folder_process import MYLOG
"""处理并行与采样"""


def timing_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        class_name = getattr(func, '__qualname__', None)

        MYLOG(f"函数 {class_name}的执行时间为：{execution_time:.3f} 秒")
        MYLOG()
        return result

    return wrapper


def training(func):
    # 训练时分batch并打印参数
    def wrapper(*args, **kwargs):
        start_time = time.time()
        data_num = args[1].shape[0]
        train_epoch = kwargs["config"].train_epoch
        batch_size = kwargs["config"].batch_size

        batch_size = min(batch_size, args[1].shape[0])
        
        batch_times = int(np.floor(data_num / batch_size))
        print_epoch = train_epoch // kwargs["config"].print_times_when_training

        MYLOG(kwargs["string"])
        MYLOG(f"共{data_num}个数据")

        now_epoch = 0
        while now_epoch < train_epoch:
            # index_rand = kwargs["get_train_sequence"](args[1])
            index_rand = torch.randperm(args[1].shape[0])
            for i in range(batch_times):
                index = index_rand[i*batch_size: (i+1)*batch_size]
                s1 = time.time()
                # 选择batch
                new_list = []
                for item in args:
                    if type(item) == torch.Tensor:
                        new_list.append(item[index])
                    else:
                        new_list.append(item)
                my_string = func(*new_list)

                if now_epoch % print_epoch == 0 or now_epoch == train_epoch - 1:
                    MYLOG(f'{now_epoch}/{train_epoch}\t{my_string}')
                now_epoch += 1

        end_time = time.time()
        execution_time = end_time - start_time
        MYLOG(f"训练耗时{execution_time:.3f} 秒")
        return my_string

    return wrapper


def sampler_episode(config, agent_cpu):
    data = np.ones((3*config.max_steps_episode, config.all_dim)) * np.nan
    data_idx = 0

    env = gym.make(config.env_name)
    all_step = 0

    def filling_with_zero(mat):
        return_mat = np.zeros(config.history_mask_length * mat.shape[1])
        mat = mat.flatten()
        return_mat[:mat.shape[0]] = mat
        return return_mat


    while all_step < config.max_steps_episode:
        s_now = env.reset()[0]
        now_step = 0
        final_reward = 0

        history = np.zeros((1, config.obs_dim + config.a_dim))
        history[0, :config.obs_dim] = s_now[:config.obs_dim]
        mask = np.ones((1, 1))
        hc_length = config.hc_length

        hc = agent_cpu.get_hc_before_history(torch.Tensor(s_now).reshape(1, -1)).reshape(-1).numpy()
        h0, c0 = hc[:hc_length], hc[hc_length:]

        first_step = True
        


        transition = np.zeros((config.all_dim,))
        transition[config.idx_list['state']] = s_now.copy()
        transition[config.idx_list['done']] = -1
        # data = np.vstack((data, transition))
        data[data_idx] = transition
        data_idx += 1

        s_now, _, _, _, _ = env.step(np.zeros(config.a_dim))

        
        input_history = np.concatenate([s_now[:config.obs_dim], filling_with_zero(history)])
        input_mask = filling_with_zero(mask)

        while True:
            transition = np.zeros((config.all_dim,))

            out_put = agent_cpu.forward(torch.concatenate([torch.Tensor(s_now), torch.randn(config.a_dim), torch.Tensor(input_history), torch.Tensor(input_mask), torch.Tensor(h0), torch.Tensor(c0)]).unsqueeze(0))
            a, h0, c0 = torch.split(out_put, [config.a_dim, hc_length, hc_length])
            action = a.detach().numpy().flatten()
            h0, c0 = h0.detach().numpy().flatten(), c0.detach().numpy().flatten()



            s_next, reward, done, info, _ = env.step(action)
 
            noise_std = config.noise_para * np.abs(s_next)
            noise = np.random.normal(loc=0.0, scale=noise_std)
            s_next = s_next + noise


            
            # hc = agent_cpu.get_hc_before_history(torch.Tensor(s_now).reshape(1, -1)).reshape(-1)
            # MYLOG((hc - out_put.reshape(-1,)[config.a_dim:]).square().mean())

            transition[config.idx_list['state']] = s_now.copy()
            transition[config.idx_list['action']] = action
            transition[config.idx_list['reward']] = min(100, max(reward, -100))
            transition[config.idx_list['state_next']] = s_next.copy()
            transition[config.idx_list['done']] = done
            transition[config.idx_list['obs']] = s_now[:config.obs_dim].copy()
            transition[config.idx_list['obs_next']] = s_next[:config.obs_dim].copy()


            transition[config.idx_list['history']] = input_history
            transition[config.idx_list['mask']] = input_mask

            history = np.concatenate([history, [np.concatenate([s_now[:config.obs_dim], action])]], 0)[-config.history_mask_length:]
            mask = np.concatenate([mask, np.ones((1, 1))], 0)[-config.history_mask_length:]


            
            input_history = np.concatenate([s_next[:config.obs_dim], filling_with_zero(history)])
            input_mask = filling_with_zero(mask)

            transition[config.idx_list['history_next']] = input_history
            transition[config.idx_list['mask_next']] = input_mask

            now_step += 1
            all_step += 1
            final_reward += reward
            s_now = s_next.copy()

            data[data_idx] = transition
            data_idx += 1

            if done or now_step >= config.max_steps_episode:
                data[data_idx-1, config.idx_list['end_sampling']] = 1
                data[data_idx-1, config.idx_list['final_reward']] = final_reward

                # distence = agent_cpu.alg_o.actor.get_mean_and_std(agent_cpu.alg_o.encoder_a(torch.Tensor(data[:, config.idx_list['history']]), torch.Tensor(data[:, config.idx_list['mask']])))[0] - torch.Tensor(data[:, config.idx_list['action']]).unsqueeze(1)
                # MYLOG(distence.abs().max())
                break

    data = torch.Tensor(data[:data_idx])
    return data.detach()


sampler_episode_ray = ray.remote(sampler_episode)


@timing_decorator
def sampler(config, agent):
    if config.use_ray:
        sampler_list = [sampler_episode_ray.remote(config, agent.agent_cpu) for i in range(config.ray_num)]
        results = ray.get(sampler_list)
    else:
        results = [sampler_episode(config, agent.agent_cpu) for i in range(config.ray_num)]
    
    time1 = time.time()
    buffer_tensor = torch.cat(results, dim=0)
    time2 = time.time()
    MYLOG(f"合并采样数据耗时{time2-time1:.3f}秒")

    return buffer_tensor
