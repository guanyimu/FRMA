import torch
import gym
import sys
import numpy as np



class Config:
    def __init__(self, env_name, agent_name, his_length=15):
        self.history_mask_length = his_length


        # 总共训练多少轮
        self.label = None
        
        self.agent_name = agent_name
        self.env_name = env_name
        self.buffer_size = int(5e5)

        # 训练多少轮与一轮训练多少epoch
        self.all_lun = 1

        self.noise_para=0        

        if self.env_name.startswith('fusion-'):
            self.USE_A_ENCODER = False
            self.input_noramal = True
            self.batch_size = 4096
            self.frma_epoch = 10
            self.train_epoch = 100
        else:
            self.USE_A_ENCODER = False
            self.input_noramal = True
            self.batch_size = 16384
            self.frma_epoch = 5
            self.train_epoch = 100

        self.lstm_or_gru = 1


        # 多少个epoch打印一次
        self.print_times_when_training = 5
        # 多少轮保存一次
        self.save_lun = 30
        # 训练时batch大小
        
        # self.batch_size = 1024

        env_obs_dim = {
            "InvertedDoublePendulum-v4": 5,
            "InvertedPendulum-v4": 2,
            "Hopper-v4": 5,
            "HalfCheetah-v4": 2,
            "Walker2d-v4": 8,
            "Ant-v4": 5,
            "Humanoid-v4": 25,
            "Swimmer-v4": 5,
            "HumanoidStandup-v4": 25,


            'fusion-v1': 17,
            "fusion-v2": 17,
            "fusion-v4": 17,
            "fusion-v6": 17,
            "fusion-v11": 17,
            "fusion-v21": 17,
            "fusion-v81": 17,
        }
        self.obs_dim = env_obs_dim[self.env_name]

        self.get_env_para()

        self.get_server_para()
        self.get_agent_para()

        
    def get_server_para(self):
        # 一次收集最少收集多少数据
        self.steps_for_each_sampler = int(1e5)

        # 每一个采样器最少收集多少步
        self.max_steps_episode = 1000
        self.use_ray = True

        if not '3060' in torch.cuda.get_device_name(0):
            # 在服务器上
            self.ray_num = 96
        else:
            self.ray_num = 4


    def get_agent_para(self):
        self.hidden_size = 1

        if self.env_name.startswith('fusion-'):
            
            self.hidden_width = 256

            self.lstm_layer = 3
            self.lstm_hidden_dim = 256
            self.fusion_cnn_hidden_width = 128
            self.fusion_attention_hidden_width = 128
            self.hc_length = self.lstm_hidden_dim * self.lstm_layer
            self.encoder_dim = self.hidden_width + self.fusion_cnn_hidden_width + self.fusion_attention_hidden_width
        else:
            
            self.hidden_width = 128

            self.lstm_layer = 2
            self.lstm_hidden_dim = 128
            self.hc_length = self.lstm_hidden_dim * self.lstm_layer

            self.encoder_dim = self.hidden_width


    def get_env_para(self):
        if self.env_name.startswith('fusion-'):
            self.max_nX = 10

            self.s_dim = 5219 + 1747 + self.max_nX * 7
            self.a_dim = 8
            self.a_min = -5000
            self.a_max = 5000
            
            self.fusion_2D_dim_list = [(32, 18), (32, 18), (31, 32), (31, 32), (33, 34), (41, 31)]
            self.fusion_dim_list = []
            self.all_2D_dim = 0
            for (h, l) in self.fusion_2D_dim_list:
                self.fusion_dim_list.append(h * l)
                self.all_2D_dim += h * l

            self.fusion_mlp_dim = self.s_dim - self.max_nX * 7 - self.all_2D_dim

        else:
            env = gym.make(self.env_name)
            self.s_dim = env.observation_space.shape[0]
            self.a_dim = env.action_space.n if isinstance(env.action_space, gym.spaces.Discrete) else env.action_space.shape[0]
            self.a_min = (env.action_space.low if hasattr(env.action_space, 'low') else None)[0]
            self.a_max = (env.action_space.high if hasattr(env.action_space, 'high') else None)[0]

        
        # 读取多少步的history数据
        # 如果设置为1则表示只用最近的一步观测
        self.history_data_length = (self.obs_dim+self.a_dim) * self.history_mask_length + self.obs_dim

        # 字典表示维度与名称
        idx_dir = {
            "state": self.s_dim,
            "state_before_history": self.s_dim,
            "state_before_history_next": self.s_dim,
            "action": self.a_dim,
            "log_p": self.a_dim,
            "reward": 1,
            "done": 1,
            "state_next": self.s_dim,

            "obs": self.obs_dim,
            "obs_next": self.obs_dim,
            "history": self.history_data_length,
            "history_next": self.history_data_length,
            "mask": self.history_mask_length,
            "mask_next": self.history_mask_length,

            "end_sampling": 1, # 该幕是否采集完毕了,如果是达到了1000步但没有done,这里就会是true
            "sample_with_pretianed_model": 1 ,

            "final_reward": 1,

            "loss_q_for_per": 1,
        }

        self.idx_list = {}

        now_idx = 0
        for key, value in idx_dir.items():
            start_idx = now_idx
            end_idx = start_idx + value
            now_idx = end_idx
            self.idx_list[key] = torch.arange(start_idx, end_idx)

        self.all_dim = now_idx


