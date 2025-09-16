import matlab.engine
import sys
from algorithm.utils.folder_process import get_installed_location
import os
import numpy as np
import time

start = time.time()

fusion_path = get_installed_location()
fusion_path = os.path.join(fusion_path, 'nuclear')

eng = matlab.engine.start_matlab()
eng.addpath(eng.genpath(fusion_path))

env = eng.my_fusion_environment()

for i in range(100):
    env = eng.step(env, np.array([0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]).reshape((8, 1)))
    # s = eng.get_state(env)
    # o = eng.get_observation(env)
    # MYLOG(i)
    # MYLOG()

end = time.time()
MYLOG(end-start)