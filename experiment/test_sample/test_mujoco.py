import gym
import numpy as np


# 测试mujoco环境是否能跑起来
# 出现一个小人来回来去摔倒就行了

# env = gym.make('Humanoid-v4', render_mode='human')
env = gym.make('Humanoid-v4')

# 重置环境
observation = env.reset()

for _ in range(1000):
    # env.render()
    
    # 随机选择一个动作
    action = env.action_space.sample()
    
    # 执行动作
    observation, reward, done, info, _ = env.step(action)
    print(reward)
    
    # 检查是否完成
    if done:
        observation = env.reset()

env.close()
