import matlab.engine
import sys
from algorithm.utils.folder_process import get_installed_location
import os
import time
import ray

# 定义一个 Actor 来启动和管理 MATLAB 引擎
@ray.remote
class MatlabWorker:
    def __init__(self):
        self.eng = matlab.engine.start_matlab()
        fusion_path = get_installed_location()
        self.eng.addpath(self.eng.genpath(os.path.join(fusion_path, 'nuclear')))
        self.eng.addpath(self.eng.genpath(os.path.join(fusion_path, 'test')))

    def run_episode(self):
        # 执行 MATLAB 操作
        self.eng.test_env()
 
# 初始化 Ray
ray.init(log_to_driver=False)

# 创建 8 个 MATLAB Worker 实例
workers = [MatlabWorker.remote() for _ in range(4)]


for _ in range(10):
    # 并行运行任务
    start = time.time()
    results = ray.get([worker.run_episode.remote() for worker in workers])

    end = time.time()
    MYLOG(f"运行时间: {end - start} 秒")
