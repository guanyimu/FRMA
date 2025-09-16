import matlab.engine
import sys
from algorithm.utils.folder_process import get_installed_location
import os
import time


# 创建 8 个 MATLAB Worker 实例
eng = matlab.engine.start_matlab()
fusion_path = get_installed_location()
eng.addpath(eng.genpath(os.path.join(fusion_path, 'nuclear')))
eng.addpath(eng.genpath(os.path.join(fusion_path, 'test')))


for _ in range(10):
    # 并行运行任务
    start = time.time()
    eng.test_env()

    end = time.time()
    MYLOG(f"运行时间: {end - start} 秒")
